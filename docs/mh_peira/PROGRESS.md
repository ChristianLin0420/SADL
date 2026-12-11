# Execution ledger — MH-PEIRA-SVReg Gates 0–1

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
