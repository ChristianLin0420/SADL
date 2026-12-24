# Reproduction

From the SADL checkout with the sibling CPA-review archive, use Python 3.12, pandas, NumPy and Matplotlib. The report verifies [all 669 archived hashes](manifest.sha256) and the 11 worker group statuses. The previous continuation/out/t05, t11 and t17 files supply historical comparison arms. [Previous archive and prerequisites](../continuation/REPRODUCE.md)

~~~bash
W=../CPA-review/Feedback/repair
python3 -B experiments/cpa_repair/report.py "$W"
python3 -B experiments/cpa_repair/alignment.py
MPLCONFIGDIR=/private/tmp/cpa-cont-mpl python3 -B -m experiments.cpa_repair.figures "$W"
~~~

The raw 385 MiB archive remains outside Git. It includes scores, models, targets, all training logs and GPU UUID receipts. The GPU run requires the prepared PushT tree described in the previous guide, with this branch's experiments/cpa_repair directory installed. Use the original paths on a fresh prepared instance. The shared-memory path is ephemeral. Restore the earlier escape cache and blocks, continuation outputs and release checkpoint first. The commands below refuse to reuse an existing output directory.

~~~bash
set -eu
cd /root/workspaces/agent2_mh_peira_svreg/interaction_6c10218
source /root/envs/mh_peira_svreg/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
T=/dev/shm/agent2_fb14/repair
J=experiments/cpa_repair
test ! -e "$T"
bash "$J/group.sh" reconstruct 12
bash "$J/group.sh" teacher 8 128
python "$J/coverage.py" "$T" 128
for i in {0..7}; do cp "$T/logs/teacher$i" "$T/logs/pilot$i"; done
cp "$T/logs/teacher.status" "$T/logs/pilot.status"
bash "$J/group.sh" teacher 10 1024
python "$J/coverage.py" "$T" 1024
bash "$J/group.sh" cross 4
bash "$J/group.sh" students 10
bash "$J/group.sh" assess 3
bash "$J/group.sh" localize 10
bash "$J/group.sh" synthetic 4
bash "$J/group.sh" heads 6
bash "$J/group.sh" replay 6
bash "$J/group.sh" correct 12
cd "$T"
find . -type f ! -name manifest.sha256 -print0 | sort -z | xargs -0 sha256sum >manifest.sha256
~~~

The two opportunity checks passed on this data. For a new dataset apply [the original conditions](PROTOCOL.md) before expanding or fitting students. The historical students, localize and replay commands deliberately request the old hinge to reproduce the audit. The correct command uses the mixed-only loss, repeats all affected fits and checks its gradient on each worker. The primary report uses corrected outputs when available and asserts all 11 corrected methods exist. Only post-fit measurement uses validation outcomes. Diagnostic predictions use all poses in a root together. Timings include some evaluation, exclude preprocessing and vary with shared load. Corrected and historical timers cover different amounts of auditing. Compare timings within a group only.

Seed IDs 3072–3074 index training fits. The upstream checkpoint is shared. Each original batch has 32 native and 32 paired roots, or 96 rows. The balanced sampler has 48 native and 24 paired roots. Each transition has 512 updates and each reader has 256. Students use 512 steps of AdamW at 0.001 with parameter gradient clipping at 1. The paired and unpaired extensions receive identical crossed commands. Direct and physical-only controls without extra commands require less computation. The teacher tests the five scalar candidates and 48 projected iterations in the measured residual span, with small singular directions dropped below 10⁻⁵ of the leading singular value. The achieved minimum among verified candidates is retained. Exact ties keep the first candidate encountered. Floating-point checks use tolerances as recorded in teacher.py.

GPU worker placement alternates by index. Each process checks one visible CUDA device and matches its UUID against nvidia-smi. New process IDs, logs and timing data necessarily change hashes on reproduction. The manifest verifies the original snapshot. The initial heads instrumentation run omitted a prediction dictionary entry and was rerun successfully after adding it. The final logs record the successful group. Data collection and visual weights were unchanged.
