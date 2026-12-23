# Reproduction and archive guide

Use the SADL research tree based on 14a05f6 with the added [feedback package](../../../../experiments/cpa_feedback). The scripts are scoped to the two-GPU research server. The historical training and test split is recorded in [split.json](../pusht/evidence/split.json). The [source comparison](../downstream_review/SOURCES.md) and the two specifications [before branching](PROTOCOL.md) and [before adaptation](PILOT.md) provide the decision rules. These files were written locally during development. They are not an independent preregistration.

## Analyze existing runs

Run from the project checkout with NumPy, pandas and Matplotlib. The optional review PDF build also uses pdfLaTeX. The sibling evidence folder contains the rollout records, model states, RGB frames and official evaluator JSON. All CSV and plotted results can be regenerated without server access. No code in a checkpoint needs to run to audit the results.

```bash
P=experiments/cpa_feedback
V=../CPA-review/Feedback/verified
python "$P/analysis.py" "$V" hash
python "$P/mechanism.py" "$V"
python "$P/plot.py" "$V"
python "$P/validate.py" "$V"
bash "$P/render.sh"
```

[Archive inventory](archive.csv) contains byte lengths and SHA-256 digests. The full weight archive stays outside Git. Compressed success arrays for each five-action block and the candidate commands are included in this folder for independent checks. A nonzero entry in a branch hits array is the first successful primitive index (one through five) within that block. Primary success counts the first hit anywhere in the budget, including a hit followed by a miss. The end column instead checks the final physical state. Success requires the norm of joint pusher and object position errors below 20 and the wrapped block orientation error below π/9. Independent reset and replay reproduce the reference fresh successes. The native evaluator has its own unchanged termination convention.

## Rerun on the research host

Use a fresh scratch path if previous results are still needed. Paths are explicit in the scripts. The study used the existing isolated environment and the checkout containing the frozen visual archive. The sibling repo_sadl provides the unmodified evaluator. Its three entry-file hashes agree with this checkout. Verify the [input manifest](inputs.sha256). Use the existing [visual cache generator](../../../../experiments/cpa_pusht/data.py), [new physical probe paths](../../../../experiments/cpa_dynamic/scenes.py) and [earlier H1 exports](../../gate2a4/RESULTS.md) for the input artifacts. Use a consistent shell for the working tree.

```bash
cd /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218
source /root/envs/mh_peira_svreg/bin/activate
export PYTHONPATH="$PWD/src/model:$PWD/src:$PWD"
export HF_HOST=hf-mirror.com
export RUN_FEEDBACK_DIAGNOSTIC=1
bash experiments/cpa_feedback/launch.sh
```

The combined launcher reconstructs the run groups. It changes the order of some independent processes to simplify replay. The original run used overlapping waves of up to six adaptation workers, six Direct workers, four adapted CEM workers and six feedback workers distributed across the two devices. CPU simulation and native data loading competed for ten CPU cores. Times in [native_runs.csv](native_runs.csv) and [training.csv](training.csv) are measured wall times under concurrent load, not isolated throughput. Device masks are per process. The custom runners additionally check CUDA device UUID equality. The native receipts identify the mask. No claim of bitwise determinism is made. The launch directory under /dev/shm is volatile. Copy completed results and verify hashes before shutting down.

The original release files are pinned by [SADL metadata](SADL.json), [INTACT metadata](INTACT.json) and [LeWM metadata](LeWM.json). The downloader checks Git blob identities or LFS SHA-256 even when falling back to a main URL. The initial release YAML did not load in the installed evaluator. We translated the configs to JSON, constructed the unshared INTACT configuration from the matching architecture, and loaded tensors strictly. The original [LeWM release](https://huggingface.co/quentinll/lewm-pusht) required renaming old ViT layer and attention keys for the installed Transformers API. [Conversion](../../../../experiments/cpa_feedback/convert.py) checks for collisions and strict state compatibility. This is a common-evaluator measurement. It does not reconstruct the authors' entire software environment. Each native file includes package versions, history mode, candidate counts and per-start outcomes.

## Training arms and scope

- 3 released INTACT + SADL checkpoints × 2 exposure schedules. High cumulative raw command norm versus a random quarter, then a common washout. The 1,536 cached 8-frame clips split into 1,024 optimization, 256 linear readout, 256 held-out stress windows. The actual probe fit uses 2,048 frames. Eighteen rows include the three starting models twice for paired reading.
- 19 adapted checkpoints. All eleven comparisons use seed 3072. The four main variants repeat on 3073 and 3074. The same 3072 teacher labels supervise each seed. All use 64 updates. The goal-only imitation diagnostic is a fine-tune from the same strong starting weights, not an independent scratch BC model. It replaces the common objective with goal-conditioned command MSE while retaining the base forward pass and its training-mode statistics.
- Successful imitation draws from 512 roots. Weighted, balanced, CPA, actor-only, shuffled, state, replay and branch prediction use the same 40 verified conflict roots with 16 draws per step. The balanced control and weighted imitation have identical mathematical objectives but different floating point operations. The shuffle uses a cyclic shift of the differential labels in a randomly sampled batch. The state head predicts scaled block position and sine and cosine of angle with privileged supervision. Feature replay uses the reference initial and goal embeddings. The Fork-inspired control compares two actions per row, the selected action and prefix eight indices away, and uses an endpoint MSE plus one quarter of the difference MSE. It lacks predecessor reconstruction and is not a full Fork-JEPA reproduction. These controls share the collected simulator budget. They differ in effective data, training loss scale and computational cost.
- The actor-only restriction applies to the extra loss on intent_actor.net. All methods except BC retain base model updates. A post-training head swap replaces that net alone. Body swaps its complement. Vision replaces the encoder and projector, including buffers. Nonvision replaces all other keys. For all swaps start from continuation and insert the selected CPA tensors. These are compatibility tests, not independent retrained readers.
- Four additional one-seed training controls use 256 updates from a common random initialization, batch 32, learning rate 1e−4, same 1,024 clips. SIGReg weight .015, SVReg weight 100, H1 weight .003 during the first half. Slow uses the last 24 of 192 channels, variance-normalized slowness with weight .01 and a learned residual multiplier per coordinate initialized at .1. See [Slow SVReg, equations and training table](https://arxiv.org/html/2611.35007v1). These implement the objective components on the local architecture and a small fraction of the training budget. Their actor is not trained and no command result from that actor is reported. Evaluate these four on common forward scoring only.
- The native controller runs 100 starts per evaluation seed, 0, 1 and 42 for Direct and released LeWM + SADL. For the original LeWM and matched actor-disabled CEM diagnostic use evaluation seed 0. Each native solve produces five blocks and executes 25 actions before replanning. All nominal starts include only causal previous commands when required. We additionally remove any starts sharing an episode with the 1,024 adaptation windows. This filter cannot remove potential pretraining overlap.
- The synthetic visual scenes vary rotation on even roots and translation on odd roots. A hidden randomly selected pose generates the goal. The two poses need not have equal reachability. The rendered green reference silhouette is separate from the target image. Feedback tests use raw-zero initial history on constructed starts, and the previous expert block at interior starts. A cyclic shift of the goal to the preceding different episode produces the cross-trajectory stress set. Reachability there is unknown. Policy actions are never picked from the diagnostic bank during closed-loop evaluation.
- All inference comparisons are exploratory. Intervals use 10,000 crossed draws of the checkpoint and evaluation-unit axes, pairing methods within each draw and retaining both poses together. Native intervals treat the 300 slots as common starts. Some belong to the same source episode. These intervals are descriptive and not simultaneous. Single-checkpoint bank contrasts resample roots. The exposed conditions and the cross-trajectory goals share data. There was no validation-selected winner or powered independent confirmation.
