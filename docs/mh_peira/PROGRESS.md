# Execution ledger — MH-PEIRA-SVReg Gates 0–1

Approved plan: current chat, 2026-12-11. Source: proposal.md supplied by user.

1. Fork: pending authenticated GitHub access. Connector has no fork endpoint;
   remote gh and isolated browser are signed out. Do not copy browser credentials.
2. Remote preflight: reachable; NVIDIA L20Y GPU 1, 81,559 MiB total, initially
   1 MiB used; driver 550.127.08; 508 GiB disk free; Python 3.10 available.
3. Checkout: pin SADL 45dc31a0c7019231932fe28dce28d49037a8cdda and
   PEIRA fb69bfc50705db0754f5534471487e63651aaf0a.
4. Environment: being provisioned in /root/envs/mh_peira_svreg.
5. Mathematical audit: MATHEMATICS.md written before implementation.
6–7. Losses and tests: tests written first; remote RED/GREEN results pending.
8–11. Synthetic study, pilot, frozen benchmark, Hessians and frequency sweep: pending.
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

## Shared interfaces

- Loss input [B,T,D], uncentered moments; diagnostics detach; T>max(horizons).
- Exact gradients and Hessians use current moments; EMA training is approximate.
- Benchmark train/validation/test episodes and pilot/evaluation seeds are disjoint.
- Methods share data, initial encoder and predictor where method permits.
