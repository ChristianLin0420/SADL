# PushT conditional alignment experiment

The pilot is confined to PushT. Read [the frozen design](../../docs/mh_peira/conditional/reset/README.md) and [the derivation](../../docs/mh_peira/conditional/reset/THEORY.md). These scripts rely on the existing SADL, INTACT and released assets in the staged server environment. The tmux entry points are specific to that checkout. Use a fresh output directory for an independent rerun. The queue resumes existing checkpoints and skips completed fits.

## Protocol

- The staged source is /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218. The evaluator in the sibling repo_sadl is revision 09753cf50a67e0bd9a832a4c7f667c03013e2a41. Use the existing environment /root/envs/mh_peira_svreg. Copy experiments/cpa_reset and src/mh_peira_svreg/conditional_alignment.py at their relative paths. gpu.sh exports the exact PYTHONPATH, CPU thread settings, and one physical GPU. Training receipts verify the CUDA UUID against nvidia-smi. Only the numbered GPU is visible to each fit.
- Cache the 2,336,736 expert frames on tmpfs with liblz4. The source remains immutable. Each cache worker writes a disjoint set of chunks. Check the completion status before training. The host smoke compares 12 frames byte-for-byte to HDF5. Cache, split, logs and models live at /dev/shm/agent2_fb14/reset. The local mirror is essential on ephemeral machines.
- Split seed 93051 assigns 16,816 train, 934 probe-fit and 935 probe-evaluation trajectories. All 40-row windows supply eight observations five rows apart. The 1,447,026 valid training starts are permuted once for each seed. Drop the last 114 rows for 5,652 global updates of 256 windows each. Original released action normalization is shared across arms. The native panel reuses dataset episodes, including 90 of the 100 inside the new train split. The secondary panel uses 100 different episodes drawn without replacement from probe evaluation, excluding official starts by episode. Native protocol with the split manifest recomputes its normalizers on training rows for that secondary panel. It is a development check.
- Single-GPU full batch, BF16, one fresh ViT tiny per fit. INTACT + SADL with the release config, seven adjacent teacher-forced predictions, three-step history, attached local intent, detached final goal, NLL coefficients .10 and .05, SIGReg .015 and SADL .01. Use AdamW, LR .0005, cosine decay after 1% warmup, decay .001 and gradient clipping at 1. The research wrapper mirrors the single-task path without altering upstream defaults. Single-device normalization and episode splitting differ from the published distributed run. Do not pool the release and new training rows.
- Auxiliary arms maximize the cross-episode product by subtracting tau times the score. J compresses both ends. S exposes the fixed reference on alternating ends and averages the two terms. Forward exposes the successor only. Reference PCA uses 32,768 training frames sampled with seed 93052. Frozen PCA and the fivefold command regressors use training episodes only. Split episode parity inside each minibatch for moment products. Batch normalization and online whitening couple the two groups, so this score has no exact unbiasedness guarantee. The Cholesky ridge is .01 times average variance, floored at 1e-6. Both codes use a per-root-dimension scale. A constant test accompanies four standardized innovation tests at half amplitude.
- Calibration uses 64 fixed batches and common initial model seed 9500, with no optimizer updates. Median full encoder gradient norm ratio targets 10% separately per auxiliary arm. ViT row recomputation reduces memory. The primary sample seeds are 9501, 9502 and 9503. Later relative gradients can drift. The fixed tau values never respond to validation or simulator outcomes.
- The order test makes two blocks of 565 batches, each using prediction error for the mean next command from a cross-fitted previous-command regression. Pair opposite error quantiles in bins of initial body positions, phase and a distance proxy. Match leftover medians across adjacent strata. State enters only the experimental matching step. Swap blocks, then reuse the unaltered 4,522-batch suffix. Prefix weights, AdamW moments and RNG are restored at the fork. Prefix and continuation logs share the 20% boundary. The fast BF16 backend is nondeterministic. A deterministic diagnostic replays each arm on a smaller batch.
- Probes fit ridge on the last step with one sampled window per episode, plus a fixed random ReLU expansion as a nonlinear check. The nuisance design contains the other body, phase, phase squared and the 35 primitive commands preceding the evaluated transition. The T-block targets are x, y, sine and cosine of its angle. The incremental score is one minus residual MSE with the code divided by residual MSE without it, after training-set target standardization. Code shuffles stay on their own side of the probe split. The reference sample-size sensitivity check uses eight draws per episode with replacement. Multiple frames are clustered within episode.
- Primary success uses the unaltered Direct and CEM evaluator, 100 public seed-0 roots, goal offset 25 and budget 50, 300 × 30 CEM, no actor warm start for CEM. Only final checkpoints are scored. Observers run alongside training. Elapsed GPU time includes contention, so it is unsuitable for latency claims.

## Reproduction

Prerequisites include the sibling evaluator, existing cpa_feedback modules, the PushT expert HDF5 and pinned checkpoints in /dev/shm/agent2_fb14/hf. Check hashes in the run artifacts. On a fresh scratch area of the staged checkout run

~~~bash
export CUDA_VISIBLE_DEVICES=0,1
J=experiments/cpa_reset
T=/dev/shm/agent2_fb14/reset
mkdir -p "$T"/{out,images,logs,probes}
bash "$J/eval.sh" refs &
refs=$!
bash "$J/group.sh" cache 5
wait "$refs"
bash "$J/group.sh" host 2
bash "$J/gpu.sh" 1 prepare
bash "$J/gpu.sh" 0 calibrate
bash "$J/gpu.sh" 1 check
bash "$J/gpu.sh" 1 sweep
bash "$J/gpu.sh" 1 sgd
bash "$J/gpu.sh" 1 ceiling
bash "$J/gpu.sh" 1 audit_order
bash "$J/gpu.sh" 1 disjoint
CUBLAS_WORKSPACE_CONFIG=:4096:8 bash "$J/gpu.sh" 1 replay --deterministic
bash "$J/launch.sh"
for g in 0 1; do
  tmux new-session -d -s agent2_secondary$g "bash $J/secondary.sh $g >>$T/logs/secondary$g 2>&1"
done
~~~

On the original run, the first two independent host fits started before calibration. The queue waits for their named sessions and recognizes their completion receipts. This saves time and leaves their training inputs unchanged. On a clean reproduction launch.sh handles those two fits itself. To mirror logs and immutable markers from the local review checkout and generate the report in a second shell, use

~~~bash
bash experiments/cpa_reset/mirror.sh
python3 experiments/cpa_reset/report.py ../CPA-review/Feedback/reset docs/mh_peira/conditional/reset/run
~~~

The mirror excludes the raw frames and live optimizer snapshots. The compact tables and figures belong in Git. The full per-episode JSON, per-seed synthetic rows and binary model files remain outside the repository.

## Additional audits

The extra workers can run alongside the queue. Run each watcher once per device. Pressure requires secondary results, and cross requires the completed panel. The final verification waits for the observer and panel output before invocation.

~~~bash
bash "$J/group.sh" panel 4
for g in 0 1; do
  for role in secondary cross pressure; do
    name=agent2_${role}$g
    tmux has-session -t "=$name" 2>/dev/null || tmux new-session -d -s "$name" "bash $J/$role.sh $g >>$T/logs/$role$g 2>&1"
  done
done
bash "$J/gpu.sh" 0 rotation
bash "$J/gpu.sh" 1 directional
bash "$J/group.sh" decompose 2
bash "$J/gpu.sh" 0 verify
~~~

The last four commands require the ordinary host checkpoints, all ordinary final models for decompose and all observations for verify. The final review archive also contains the command arrays, cloned poses and all physical endpoints. Cross compares a native five-block prediction to an encoded realized endpoint. Both scores use exactly the same paired batch for encoding goals. A first implementation compared different goal batch shapes and failed the numerical check. It was corrected before scoring. Each candidate is counted as successful on its first hit within the 25-step open loop. No action in this analysis goes into the deployment policy.

The host pressure diagnostic evaluates the S gradient at the host checkpoint without applying it. All other fits use their actual auxiliary. Each checkpoint uses three matched batches with a fresh regularizer and reset RNG, before the optimizer. The directional diagnostic freezes the fitted network except the final projector matrix and uses an additive tangent defined by orthogonal probe axes. It computes centered finite differences of the gradient field in the actual precision. The terminal-goal stop gradient makes a scalar Hessian interpretation inappropriate. All conditional channel sensitivity checks are retrospective and excluded from model selection.
