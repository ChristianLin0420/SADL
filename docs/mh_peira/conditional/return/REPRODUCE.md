# Reproducing the conditional return study

## Saved evidence

The [implementation](../../../../experiments/cpa_return) and [decision archive](decisions.npz) are versioned. The larger sibling folder `../CPA-review/Feedback/return` contains scene data, features, hit times, model weights, evaluation sidecars, logs and device records. The previous [archive](../feedback/archive.csv) supplies baseline evaluator results, snapshots and teacher checkpoints. Use the original sibling paths or supply an equivalent path. The new archive excludes temporary redundant data arrays, dataset images for the ordinary starts, and the evaluator's working cache. Regenerate those from the indices and original dataset. No private weights or full input datasets are committed here.

From the SADL review checkout use Python with NumPy, pandas and Matplotlib.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
w=../CPA-review/Feedback/return
bash experiments/cpa_return/rebuild.sh "$w"
```

The checker validates files against the server snapshot, reconstructs all 1,024 response matrices, tests the regret inequalities and agreement with repeated deterministic trajectories, checks all 3,600 online decisions and verifies the episode IDs against the archived official evaluation. The snapshot is for the supplied archive. New training runs have different timestamps, logs and possibly numerical outputs. Use a new manifest for an independent rerun.

The standalone decision archive has q in split order 512/256/256, physical bank order 0…15. truth has three rows of checkpoints in order 3072–3074 and 812 starts in order 300 audit then 512 new. Each method's suffix _s contains 256 shifted common tables per fit, _r contains all 812 native tables and _log gives 17 logged training steps with objective, A, B, ordinary loss, auxiliary loss, gradient norm and multiplier. Only the constrained variants use the multiplier to optimize. Array official contains release hits. [Prediction margins](selection.json) use 1e20 to denote abstention. On a common bank take the first eight scores for state 0 and the last eight for state 1 before applying a deployment margin. Actor-only student rows have no gate. Their selected and raw entries coincide. The oracle maximizes over the accessible half only. Report units in the tables are fractions, except explicit counts, time and scores.

## Server dependencies and commands

The two NVIDIA L20Y devices used isolated worker masks with CUDA device UUID checks. PyTorch was 2.6.0+cu124 with Python 3.10. Use the [previous server setup and archive](../feedback/REPRODUCE.md) for the simulator, official PushT dataset, 1,536-episode visual cache, exposure checkpoints, adapted actors, released weights, archived five-action feedback branches and original evaluation sidecars. Preserve those files. The previous setup uses a research staging directory without Git metadata. Copy the current package there. Use an empty ret subdirectory on rerun, as workers can resume existing files. Jobs use the existing helper modules from experiments/cpa_feedback. Commands below are grouped by dependency. During execution independent groups overlapped on the two GPUs.

```bash
cd /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src/model:$PWD/src:$PWD"
j=experiments/cpa_return
t=/dev/shm/agent2_fb14/ret
mkdir -p "$t"/{logs,roots}
both() {
  bash "$j/gpu.sh" 0 "$1" 0 >"$t/logs/${1}0" 2>&1 &
  left=$!
  bash "$j/gpu.sh" 1 "$1" 1 >"$t/logs/${1}1" 2>&1 &
  right=$!
  wait "$left" && wait "$right"
}
bash "$j/cheap.sh"
both synthetic
bash "$j/collect.sh" 6
bash "$j/native.sh"
bash "$j/cache.sh"
bash "$j/fit.sh"
python -m experiments.cpa_return.select "$t"
bash "$j/extra.sh" distill
bash "$j/official.sh"
both probe
bash "$j/extra.sh" reader
both repeat
bash "$j/extra.sh" endpoint
both bank
```

The visibility mask is set per process in gpu.sh and official.sh. The original evaluate.py and eval/protocol.py are copied into an isolated directory and have SHA-256 digests ab47e67d49c0c427361d20827a87989e1a5ae35a7a00fd6d8015f9859a0ab6c9 and 0f1efb759cff0474829b5b5c94fee6b1ef1bebe7c0d881236939e71128671ca9 respectively. The temporary model subclass is appended to the copy only. The entry point uses the Direct transport for all four policies. Its built-in search counters exclude custom score calls. Treat raw and margin as eight-candidate search in every comparison. The two distilled actors classify a transform from the image codes and original plan with no candidate rollout. All actions after the first plan use the unchanged controller. The evaluator's archived release is reused for the exact fallback, and no new Pure CEM run is claimed. Release weight digests matched [prior records](../feedback/archive.csv) for all three seeds.

## Compute accounting and design differences

- 32,768 crossed branches include 24,576 for training and selection, plus 8,192 for shift. The ordinary adaptation and selection bank contributes 24,576. Native replay adds 19,488, the unguided test adds 8,192, repeated checks add 2,048 and learned proposals add 8,192. Each branch simulates 50 primitives, with the first hit retained. The additional 3,600 official episodes have a 50-action budget. Earlier five-action data and synthetic simulations are excluded from those totals.
- Six collectors split scene IDs between both devices, followed by up to eight feature workers, six concurrent fit workers and six concurrent online evaluations. Main fits used a frozen 8,961,346-parameter reference with 300,739 additional allocated parameters. Some branches mask inputs or leave parameters inactive. The 51 fit timers sum to 105.6 worker-seconds including scoring and serialization. This is neither wall time nor measured GPU kernel time. Shared simulation, data caching, score fitting and evaluator startup have different costs.
- Each update uses 32 paired roots and 32 ordinary contexts, AdamW with learning rate 0.001, weight decay 0.01 and clipping at 1. The objective is the paired term plus ordinary return MSE and 0.2 times the two endpoint MSE terms. Rank uses pairwise comparisons on both domains. Imitation and score-only controls omit the endpoint loss. The prior imitation control approximates the historical loss over a changed commitment. It does not reload the historical controller as a primary baseline. The additional bank does use the historical actors. The smooth row is a duplicate MSE check. Conditional adds one quarter of the action variance of the cross-pose residual difference. The intervention budget uses a projected multiplier updated on training minibatches. No feasibility guarantee is assumed.
- One current observation and one goal enter a trainable 16×16 pooled RGB branch alongside fixed codes. The reference proposal uses one previous action block. The cached rollout feature initializes its own action history at zero in normalized units, even on native starts. No additional frame-history or early-token backbone was trained. The ordinary regularizer uses MSE instead of the proposed span. Native evaluation has one learned intervention, so the full bank directly supplies the on-policy outcomes for this policy class. Repeated interventions, a new later-state collection round, and repeated stochastic uncertainty estimates remain untested. The fixed archive split replaces grouped cross-validation. The 512 new episodes exclude adaptation and archived evaluation IDs. Upstream pretraining exposure remains possible.
- The lighting probe changes scorer inputs while holding proposals and measured outcomes fixed. The swap replaces only the extra RGB branch, retaining the original frozen code. The unguided donor bank uses unrelated training commands. The learned pool contains the release and seven pre-existing adaptations, all for 3072. Its native results are conditional on that one generator and continuation. These and the endpoint-only test are diagnostic and excluded from selection.
