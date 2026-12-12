# Gate 2A review · PushT · 12 December 2026

**Hold Cube.** The midpoint switch cannot meet the primary block-readout threshold. This review uses the validation, checkpoint and partial evaluation logs captured before the server stopped accepting SSH connections. All nine final models were trained. The final evaluation package could not yet be retrieved.

## What the pilot established

The test required a particular sequence of events. A model had to acquire block information, lose it while retaining pusher information, then regain it after adding PEIRA. None of the three validation histories showed the required loss. Midpoint block R² ranged from 0.918 to 0.927. The pusher was actually less readable than the block in all three parents. This experiment therefore tests the effect of adding H1 to an already readable representation. It cannot establish or refute rescue after collapse.

The three paths shared training order, initialization and data. A continued the parent under SVReg. B added H1 at the halfway checkpoint. C used H1 from initialization. Full precision values and measured phase durations are in [observed_endpoints.csv](observed_endpoints.csv). Blank fields mean the score was not retrieved.

### Validation at the switch and final step

Each cell is block / pusher R². Scores are averages of separate x and y readouts on the projected latent.

| Seed | SVReg at switch | A · continued | B · switch | C · from scratch |
|---|---:|---:|---:|---:|
| 3072 | .9177 / .7203 | .9160 / .7075 | .9135 / .7034 | .9386 / .8828 |
| 3073 | .9243 / .9163 | .9189 / .9082 | .9211 / .9077 | .9466 / .9430 |
| 3074 | .9267 / .6818 | .9375 / .6589 | .9327 / .6428 | .9324 / .7275 |
| Mean | .9229 / .7728 | .9241 / .7582 | .9224 / .7513 | .9392 / .8511 |

B minus A was −.0017 for the block and −.0069 for the pusher. Only one seed improved block R². C minus A was +.0151 for the block and +.0929 for the pusher. The pusher change was positive in all three seeds, ranging from +.0348 to +.1753. The from-scratch result suggests an effect of early exposure on content allocation. It remains secondary and has substantial seed variation.

### Held-out primary decision

| Seed | A block R² | B block R² | C block R² |
|---|---:|---:|---:|
| 3072 | .92123 | .91989 | .92018 |
| 3073 | .92563 | .92814 | .94544 |
| 3074 | .93793 | unavailable | unavailable |

The first two B minus A changes were −.001337 and +.002509. Even the maximum possible third B score of 1 would add at most .062071. The three-seed mean therefore cannot exceed **+.0210811**, below the +.05 screening rule. This is an upper bound, not a point estimate, confidence bound or imputed result. All three cases are still required for the final paired interval.

### Scripted geometry

The push-only and block-only routes each produced 101 distinct images with a fixed goal. Re-rendering reproduced the original image hashes. Both translations cover 212 simulator units. On the seed 3074 pusher-only route, A and B mapped all 101 inputs to **one identical vector**, with exactly zero spread even at the encoder CLS output. The midpoint parent had 62 distinct projected vectors. C retained 101. A and B retained 101 distinct projected vectors on the block-only route.

| Seed | A pusher jaggedness | B pusher jaggedness | A block jaggedness | B block jaggedness |
|---|---:|---:|---:|---:|
| 3072 | 5.601 | 5.142 | 3.869 | 4.062 |
| 3073 | — | 4.259 | 1.523 | 1.738 |
| 3074 | undefined | undefined | 2.900 | 2.501 |

The dash marks a log entry unavailable locally. Undefined denotes a zero-length latent path, which fails the geometry screen. The original reporting code stopped on this case. A reporting-only fix records the null and preserves all treatment pairs and the original route. The [amendment](../GATE2A_REPORT_FIX.json) records both hashes. The encoder failure is specific to that route. A linear probe on natural episodes can use correlated cues even when moving just the pusher in this scene produces no response.

### Planning status

The first verified seed 3072 exports succeeded on 2/50 tasks for A and 3/50 for B under the frozen SADL configuration. No across-seed comparison can be inferred from these two results. The solver deployed five action blocks between plans, each containing five primitive actions. This gives 25 primitive steps between plans. The separate correction queues identical checkpoints and tasks with one block between plans to measure the requested five primitive steps. Keep those outcomes separate. Complete rollout counts, pose errors, matched wins/losses, initial goal proximity and uncertainty remain unverified.

## Execution and audit

- Frozen code c03854c863643e9f78ae6a8babc3febd8054d8ac based on c0bc6ca6df18aa527825cc286aed76b2359cc8e9. Remote reporting fix 75b33d2. All training and CEM smoke checks used physical GPU 1. No Cube work.
- PushT SHA-256 b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb. The server used an HF mirror after direct access timed out. The digest matched the original host. All 18,685 state trajectories were distinct. The split contained 14,948 training, 1,868 validation and 1,869 test episodes. Manifest digest 65cefbce250cddbcda901b5b5bf9bcec3a2f8ddfb6aa42fa41417b03ea1d3ae0.
- Eight training-start replays had zero initial position and angle error. The largest next-position error was below 0.000013. There were 1,284,216 training windows, 5,017 updates per full run, with a switch at 2,508 and 2,509 subsequent updates. Three shared parents and nine endpoints required 37,629 optimizer updates in total. Logged phase durations sum to 4.175 hours including validation and checkpoint work, excluding setup and CEM.
- Seed 9001 calibration on 32 batches chose α = .003. The median weighted gradient ratio was .28869. The .1 synthetic weight would give 9.62293. The paired 100-step checks clipped 46% and 43% of steps for SVReg and H1 respectively, used no jitter, peaked at 50,007 MiB allocated, and reproduced the next update and exported latents exactly.
- A deterministic zero-weight regression exposed a small CUDA discrepancy before the freeze. Deterministic operations and bypassing zero-weight backpropagation resolved it. The final suite passed 69 tests with three pre-existing warnings. Audit verified 12 checkpoints, exports, step histories, EMA counts, matched orders and forks. The three parent SHA-256 hashes were verified against both continuations.

| Seed | Parent SHA-256 |
|---|---|
| 3072 | 92513c579ccc88051a0c6ad2afabb09fbbc00c9891174649f4db4af6c074a925 |
| 3073 | 73aefd38971536a8d8303e5dca9ba93074b1530f1635e80f0b841a35c49068e7 |
| 3074 | d7181b7e959b59983f4cf342ac67760adb22b4fa2789ac39979ef9d7adae945e |

## What to test next

First recover the complete evaluation outputs. Before expanding tasks, test whether the pusher-insensitive case repeats across controlled positions and whether the image perturbations include the entire pusher. Check the encoder and projector separately. Distinguish pose readout from sensitivity to action-conditioned movement. For an actual rescue study, preregister a separate capacity stress test with matched initializations, and select eligible checkpoints using validation alone. Keep these analyses separate from the present negative pilot. Avoid a visual strict-saddle claim or an MH benefit claim.

The [protocol](../GATE2A.md) includes reproduction commands. The original remote outputs are under `/root/workspaces/agent2_mh_peira_svreg/repo_sadl/runs/gate2a`. Preserve the checkpoints and check `planning.exit`, `review.exit`, `review/results.json`, and `review/primitive5_deltas.json` before considering any reruns.
