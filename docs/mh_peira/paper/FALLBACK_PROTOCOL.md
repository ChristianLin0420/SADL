# Independent lower-target replay

The original [confirmation decision](../cube_lift/evidence/confirmation_decision.json) and its [protocol](../cube_lift/PROTOCOL.md) are archived. This follow-up checks reproducibility on the same goals and checkpoints. It estimates lower-target behavior under independent numerical executions.

## Frozen comparison

- Use all 160 confirmation lower goals and all 36 checkpoints across 12 seed families and three objectives. Run 5,760 paired comparisons, with 11,520 individual executions.
- Restore the same integration states, use the same planner and image router, and draw common noise by task ID and replan index. Independently execute both policies and alternate order by seed parity. Fix all CEM shapes at eight tasks per batch. For efficiency, group the lower goals together in stable task order. This differs from the earlier mixed-direction batch composition and applies equally to both policies.
- Preserve the original 4 cm first-hit rule, 50 executed actions, 25-command horizon, five-command execution prefix and 160 × 8 proposal budget. Report all trials. Compare the replayed standard policy with the archived standard policy to quantify the sensitivity to the combined change in execution and batch composition.
- Require physical GPU 0 for CUDA and EGL. Verify both active devices and record each trial's device identifiers and SHA-256 hash.

## Outcomes and uncertainty

The primary contrast is paired success with the matched policy minus paired success with standard CEM within each arm. Also report paired wins and losses, hit-time agreement, contact counts, exact executed commands and maximum absolute coordinate difference. Compare crossed 95% one-sided lower bounds with the original −3 percentage point margin. Crossed resampling holds matched policies together and resamples seed families and whole goals 10,000 times. If every pair agrees, the resulting zero-width interval is descriptive of resampling the sampled cells.

For a conservative sensitivity bound, mark a goal harmful if any of the 36 checkpoints succeeds under standard CEM and fails under the independent matched-policy execution. A one-sided exact binomial upper limit on the frequency of such goals bounds the average loss for this fixed suite of checkpoints and paired execution protocol, assuming the goal indicators are independent Bernoulli draws from the same lower-goal population. The shared 160 goals count once. This sensitivity bound leaves uncertainty across future checkpoints and repeat executions open. Report the original exact false-route interval separately.

## Numerical control

Repeat standard CEM twice, and run the matched policy once, on two preselected eight-goal lower-only packs with seed 4300 from each arm. One pack includes task 145 from the prior discrepancy audit and the other includes task 253. Compare hashes of integration states, rendered inputs, goal embeddings, noise, scored candidate commands, cost values, elite indices, returned plans and executed prefixes. Record the first observed divergence and distinguish upstream differences from their consequences. Synchronization for instrumentation can change execution timing. These traced repeats complement the uninstrumented independent audit and leave the original registered decision in place.

After the lower-only controls, a diagnostic repeated the same traced comparisons on the five archived mixed-direction packs containing the original six discrepant fallback cases. The diagnostic retains the original eight-task membership and reports the 20 lower goals separately from the lift neighbors. It does not add lower goals or alter the main replay analysis.

[Execution](../../../experiments/cube_lift/fallback_audit.py) · [Analysis](../../../experiments/cube_lift/analyze_fallback.py)
