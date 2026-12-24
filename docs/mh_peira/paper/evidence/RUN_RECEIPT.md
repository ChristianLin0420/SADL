# Fallback run receipt

## Provenance

- Results use the Cube inputs archived in research revision [aaef69a](https://github.com/ChristianLin0420/SADL/commit/aaef69aca444df7ce523f31df6c3417bd71d3b1b).
- The server checkout was at the inherited base `09753cf`. Its study source included the already archived Cube changes copied into that checkout. The fallback runner and analysis were added to that workspace. [Server hashes](source.sha256).
- The original decision and goal manifest hashes agree byte for byte between the study server and the review checkout. Each frozen model verifies its own contract and weight hashes before evaluation.
- The main rollout function and analysis match the corresponding archived server source. The diagnostic wrapper received a later output-path adjustment for lower-only compatibility. That adjustment leaves the primary execution function identical.
- Each fresh rollout verified one visible CUDA device, physical GPU 0 UUID `GPU-3a4cdf66-9523-d76b-aa55-817e4655cc7d` and EGL ordinal zero. No GPU 1 trial was run.
- Robot-state resets, deterministic planner noise and production grading were inherited from the original cube study. The independent audit grouped lower-only tasks in eight-task packs. Trace controls separately retained the implicated original mixed-direction packs.

## Verification

The [verification log](verification.log) records the direct-energy gradient, permutation and curvature checks. The regression suite passed 41 tests. The test with the earlier GPU assignment was deselected.

The first launcher attempt stopped during setup because its routing receipt parent directory was missing. This attempt saved no trial. The launch was restarted with an explicit receipt path. Independent results come from the four successful retry workers and the separately run trace controls.

- [Trial hashes](independent_files.csv) · [Per-pair outcomes](independent_pairs.csv) · [Summary](independent_summary.json)
- [Lower-only trace receipt](trace_receipt.json) · [Original-pack trace receipt](mixed_trace_receipt.json)
- [SVReg trace hashes](hashes_4300_A.json) · [Late-H1 trace hashes](hashes_4300_L.json) · [Shuffled trace hashes](hashes_4300_C.json) · [Mixed-pack traces](mixed_hashes_4300_L.json)

Raw trial files and worker logs are stored at `runs/cube_lift/paper_fallback` in the remote research checkout. The unrounded position and command traces remain in the per-checkpoint trial files. The paired CSV verifies their summary fields against the terminal simulator trajectories and records every achieved first hit.
